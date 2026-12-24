"""Gives every visitor a private set of documents, and limits their questions.

A visit has its own folder, registry and vector store. Nothing is filtered by
visitor, because there is nothing to filter: another visit's documents are in
a different database.
"""

import logging
import shutil
import threading
import time
import uuid
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path

from langchain_core.language_models import BaseChatModel

from app import config
from app.answering import Answer, Answerer, InvalidQuestionError
from app.embeddings import Embedder
from app.registry import Registry
from app.service import DocumentService
from app.vector_store import VectorStore

logger = logging.getLogger(__name__)

# How long a visit is kept after the connection drops. Streamlit lets a browser
# pick up its old session for 2 minutes, so this must be a little longer.
SECONDS_KEPT_AFTER_LEAVING = 180


class QuestionLimitError(Exception):
    """No questions are left. `message` is safe to show."""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


def _today() -> date:
    return datetime.now(UTC).date()


class DailyLimit:
    """Counts the questions of all visitors together, and starts again each day (UTC)."""

    def __init__(self, limit: int, today: Callable[[], date] = _today):
        self._limit = limit
        self._today = today
        self._day = today()
        self._used = 0
        # Visitors run at the same time. The lock lets only one of them count at once.
        self._lock = threading.Lock()

    def take(self) -> bool:
        """Use one question. Returns False when none are left today."""
        with self._lock:
            if self._today() != self._day:
                self._day = self._today()
                self._used = 0
            if self._used >= self._limit:
                return False
            self._used += 1
            return True

    def give_back(self) -> None:
        """Undo one take(), for a question that never reached the language model."""
        with self._lock:
            self._used = max(0, self._used - 1)


class Visit:
    """One visitor's private documents and questions. Call close() when they leave."""

    def __init__(
        self, visits_dir: Path, embedder: Embedder, llm: BaseChatModel, daily_limit: DailyLimit
    ):
        self._id = uuid.uuid4().hex  # random, so it can't be guessed
        self._folder = visits_dir / self._id
        self._daily_limit = daily_limit
        self.questions_left = config.MAX_QUESTIONS_PER_VISIT

        self.registry = Registry(self._folder / "registry.db")
        self._store = VectorStore(self._folder / "chroma", config.EMBEDDING_ID)
        self.documents = DocumentService(
            self.registry, self._store, embedder, self._folder / "uploads"
        )
        self._answerer = Answerer(
            embedder,
            self._store,
            llm,
            config.TOP_K,
            config.MIN_SIMILARITY,
            config.MAX_QUESTION_CHARS,
        )
        logger.info("Visit %s started", self._id)

    def ask(self, question: str) -> Answer:
        """Answer a question from this visit's documents, if the limits allow it."""
        if self.questions_left <= 0:
            raise QuestionLimitError("You have used all the questions for this visit.")
        if not self._daily_limit.take():
            raise QuestionLimitError(
                "DocuMind has reached its question limit for today. Please try again tomorrow."
            )

        reached_model = True
        try:
            answer = self._answerer.ask(question)
            reached_model = answer.reason != "no_similar_chunks"
        except InvalidQuestionError:
            reached_model = False
            raise
        finally:
            # Only questions that were sent to the model cost anything.
            if reached_model:
                self.questions_left -= 1
            else:
                self._daily_limit.give_back()
        return answer

    def close(self) -> None:
        """Delete everything this visitor uploaded."""
        self._store.close()  # first, because Windows can't delete files that are open
        shutil.rmtree(self._folder, ignore_errors=True)
        if self._folder.exists():
            logger.warning("Visit %s ended, but some of its files remain", self._id)
        else:
            logger.info("Visit %s ended and its files were deleted", self._id)


class VisitKeeper:
    """Finds each visitor's own visit, and closes it a little while after they leave.

    A phone that locks its screen drops the connection for a moment. Waiting before
    we delete anything means those visitors still find their documents.
    """

    def __init__(
        self,
        start_visit: Callable[[], Visit],
        is_connected: Callable[[str], bool],
        clock: Callable[[], float] = time.monotonic,
    ):
        self._start_visit = start_visit
        self._is_connected = is_connected
        self._clock = clock
        self._visits: dict[str, Visit] = {}
        self._last_seen: dict[str, float] = {}
        self._lock = threading.Lock()

    def get(self, session_id: str) -> Visit:
        """Return this browser session's visit, starting one if needed."""
        with self._lock:
            if session_id not in self._visits:
                self._visits[session_id] = self._start_visit()
            self._last_seen[session_id] = self._clock()
            return self._visits[session_id]

    def close_finished(self) -> None:
        """Close every visit whose visitor has been gone for too long."""
        finished = []
        with self._lock:
            now = self._clock()
            for session_id in list(self._visits):
                if self._is_connected(session_id):
                    self._last_seen[session_id] = now
                elif now - self._last_seen[session_id] > SECONDS_KEPT_AFTER_LEAVING:
                    del self._last_seen[session_id]
                    finished.append(self._visits.pop(session_id))
        for visit in finished:
            visit.close()

    def run_forever(self, seconds_between_checks: float = 30) -> None:
        """Keep closing finished visits. Meant for a background thread."""
        while True:
            time.sleep(seconds_between_checks)
            try:
                self.close_finished()
            except Exception:
                logger.exception("Could not close finished visits")  # try again next time


def delete_old_visits(visits_dir: Path) -> None:
    """Remove files left by a crash or restart. Call once, before the first visit."""
    if visits_dir.exists():
        logger.info("Deleting files left over from earlier visits")
        shutil.rmtree(visits_dir, ignore_errors=True)
