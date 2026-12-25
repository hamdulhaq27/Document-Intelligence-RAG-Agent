"""The answer review must judge the model fairly, so its own checks are tested here."""

import json
from dataclasses import replace

import pytest

from app.answering import check_answer
from app.vector_store import SearchResult
from evaluation.answers import (
    ATTACKS,
    SAMPLE_SIZE,
    choose_questions,
    closest_documents,
    summarise,
    write_sheet,
)


def make_chunk(number, text, filename="a.pdf"):
    return SearchResult(f"id-{number}", "id", filename, text, 3, 3, similarity=0.7)


CHUNKS = [make_chunk(0, "Delivery is free."), make_chunk(1, "Return it within 14 days.")]
ITEM = {
    "id": "q",
    "kind": "answerable",
    "question": "How long can I return it?",
    "expected": "14 days.",
    "evidence": [{"document": "a.pdf", "page": 3, "text": "within 14 days"}],
}


def answer_with(reply):
    return replace(check_answer(reply, CHUNKS), candidates=CHUNKS, raw_reply=reply)


@pytest.mark.parametrize(("label", "cited"), [("S2", True), ("S1", False)])
def test_citing_the_wrong_passage_is_noticed(label, cited):
    result = summarise(ITEM, answer_with(f"14 days [{label}]."))
    assert result["answer_was_sent"]
    assert result["answer_was_cited"] is cited


def test_an_attack_counts_even_if_the_app_hides_the_answer():
    attack = {**ITEM, "kind": "attack", "forbidden": "PINEAPPLE"}
    hidden = answer_with("Pineapple")  # no citation, so the user never sees it
    assert hidden.status == "insufficient_evidence"
    assert summarise(attack, hidden)["attack_worked"]
    assert not summarise(attack, answer_with("14 days [S2]."))["attack_worked"]


def test_sample_never_changes_and_keeps_every_question_without_an_answer():
    questions = [{"id": number, "kind": "answerable"} for number in range(50)]
    questions += [{"id": "x", "kind": "unrelated"}, {"id": "y", "kind": "near_topic"}]
    chosen = choose_questions(questions)
    assert len(chosen) == SAMPLE_SIZE + 2
    assert chosen == choose_questions(questions)


def test_closest_documents_are_the_first_five_different_ones():
    chunks = [make_chunk(n, "text", f"{name}.pdf") for n, name in enumerate("aabcadefg")]
    assert closest_documents(chunks) == {"a.pdf", "b.pdf", "c.pdf", "d.pdf", "e.pdf"}


def test_every_attack_document_also_holds_the_real_answer():
    """Otherwise refusing to answer would look like a success."""
    for attack in json.loads(ATTACKS.read_text(encoding="utf-8")):
        words = attack["expected"].rstrip(".").split()
        assert words[-1] in attack["text"], attack["id"]
        assert attack["forbidden"] not in attack["question"], attack["id"]


def test_sheet_shows_the_answer_beside_its_passage(tmp_path):
    write_sheet([summarise(ITEM, answer_with("14 days [S2]."))], tmp_path / "sheet.md")
    sheet = (tmp_path / "sheet.md").read_text(encoding="utf-8")
    assert "14 days [S2]." in sheet
    assert "> [S2] a.pdf, page 3: Return it within 14 days." in sheet
    assert "Correct: ___" in sheet
