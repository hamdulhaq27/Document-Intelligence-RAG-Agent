"""Tests for app/visits.py: privacy between visitors, clean-up and question limits.

The embedder and the language model are fakes. The registry, vector store and
files are real, because keeping them apart is exactly what is being tested.
"""

from datetime import date

import numpy as np
import pytest
from langchain_core.messages import AIMessage

from app import config
from app.answering import InvalidQuestionError
from app.visits import DailyLimit, QuestionLimitError, Visit, VisitKeeper, delete_old_visits

SALARY = b"Salary letter. Sara Khan will earn 900 dollars per month from March."


class FakeEmbedder:
    """Every text gets the same vector, so every stored chunk matches every question."""

    def embed_documents(self, texts):
        return np.array([[1.0, 0.0]] * len(texts), dtype=np.float32)

    def embed_query(self, question):
        return np.array([1.0, 0.0], dtype=np.float32)


class FakeLLM:
    def __init__(self):
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        return AIMessage(content="She earns 900 dollars [S1].")


@pytest.fixture
def start_visit(tmp_path):
    """Returns a function that starts a visit. Every visit is closed after the test."""
    visits = []

    def start(daily_limit=None):
        visit = Visit(tmp_path, FakeEmbedder(), FakeLLM(), daily_limit or DailyLimit(100))
        visits.append(visit)
        return visit

    yield start
    for visit in visits:
        visit.close()


# ---------- privacy ----------


def test_a_visitor_can_ask_about_their_own_document(start_visit):
    visit = start_visit()
    visit.documents.ingest(SALARY, "sara.txt")

    answer = visit.ask("What does Sara earn?")

    assert answer.status == "answered"
    assert answer.citations[0].filename == "sara.txt"


def test_a_visitor_never_sees_another_visitors_document(start_visit):
    visitor_a, visitor_b = start_visit(), start_visit()
    visitor_a.documents.ingest(SALARY, "sara.txt")

    answer = visitor_b.ask("What does Sara earn?")

    assert answer.reason == "no_similar_chunks"
    assert answer.candidates == []
    assert visitor_b.registry.list_documents() == []


def test_uploading_the_same_file_does_not_reveal_another_visitors_copy(start_visit):
    visitor_a, visitor_b = start_visit(), start_visit()
    visitor_a.documents.ingest(SALARY, "sara.txt")

    result = visitor_b.documents.ingest(SALARY, "mine.txt")  # no DuplicateDocumentError

    assert result.filename == "mine.txt"


# ---------- clean-up ----------


def test_closing_a_visit_deletes_only_its_own_files(start_visit, tmp_path):
    visitor_a, visitor_b = start_visit(), start_visit()
    visitor_a.documents.ingest(SALARY, "sara.txt")
    visitor_b.documents.ingest(SALARY, "mine.txt")
    assert len(list(tmp_path.iterdir())) == 2

    visitor_a.close()

    assert len(list(tmp_path.iterdir())) == 1
    assert visitor_b.ask("What does Sara earn?").status == "answered"


def test_files_left_by_a_crash_are_deleted_at_startup(tmp_path):
    visits_dir = tmp_path / "visits"
    (visits_dir / "old-visit" / "uploads").mkdir(parents=True)
    (visits_dir / "old-visit" / "uploads" / "private.pdf").write_bytes(b"secret")

    delete_old_visits(visits_dir)
    delete_old_visits(visits_dir)  # nothing left to delete: not an error

    assert not visits_dir.exists()


def test_a_visit_survives_a_short_disconnection_but_not_a_long_one(start_visit, tmp_path):
    connected = {"phone"}
    now = 0.0
    keeper = VisitKeeper(start_visit, lambda session: session in connected, clock=lambda: now)
    visit = keeper.get("phone")

    connected.clear()  # the screen locks, and the connection drops
    now = 100.0
    keeper.close_finished()
    assert keeper.get("phone") is visit  # back within 3 minutes: same documents

    now = 300.0
    keeper.close_finished()
    assert list(tmp_path.iterdir()) == []  # gone for 200 seconds: deleted


def test_a_connected_visitor_can_read_for_hours_without_losing_anything(start_visit):
    now = 0.0
    keeper = VisitKeeper(start_visit, lambda session: True, clock=lambda: now)
    visit = keeper.get("reader")

    now = 10_000.0
    keeper.close_finished()

    assert keeper.get("reader") is visit


def test_each_browser_session_gets_its_own_visit(start_visit):
    keeper = VisitKeeper(start_visit, lambda session: True)

    assert keeper.get("a") is not keeper.get("b")
    assert keeper.get("a") is keeper.get("a")


# ---------- question limits ----------


def test_a_visit_runs_out_of_questions(start_visit, monkeypatch):
    monkeypatch.setattr(config, "MAX_QUESTIONS_PER_VISIT", 2)
    visit = start_visit()
    visit.documents.ingest(SALARY, "sara.txt")
    visit.ask("One?")
    visit.ask("Two?")

    with pytest.raises(QuestionLimitError):
        visit.ask("Three?")


def test_the_daily_limit_is_shared_by_all_visitors(start_visit):
    daily_limit = DailyLimit(1)
    visitor_a, visitor_b = start_visit(daily_limit), start_visit(daily_limit)
    visitor_a.documents.ingest(SALARY, "sara.txt")
    visitor_b.documents.ingest(SALARY, "mine.txt")
    visitor_a.ask("One?")

    with pytest.raises(QuestionLimitError):
        visitor_b.ask("Two?")


def test_questions_that_never_reach_the_model_are_free(start_visit):
    daily_limit = DailyLimit(1)
    visit = start_visit(daily_limit)
    before = visit.questions_left

    visit.ask("Nothing is uploaded, so Gate A stops this.")
    with pytest.raises(InvalidQuestionError):
        visit.ask("   ")

    assert visit.questions_left == before
    assert daily_limit.take()  # the only question of the day is still there


def test_the_daily_limit_starts_again_the_next_day():
    today = date(2026, 12, 24)
    limit = DailyLimit(1, today=lambda: today)
    assert limit.take()
    assert not limit.take()

    today = date(2026, 12, 25)

    assert limit.take()
