"""The evaluation is only worth trusting if its own arithmetic and labels are right."""

import pytest

from app.chunking import chunk_pages, remove_repeated_edges
from app.config import CHUNK_OVERLAP, CHUNK_SIZE, MIN_PAGE_CHARS
from app.ingestion import extract_pdf, extract_txt
from app.vector_store import SearchResult
from evaluation.download import load_papers, matches, paper_url
from evaluation.retrieval import (
    VISIT_SIZE,
    first_hit,
    hit_rate,
    holds_answer,
    load_test_set,
    mean_reciprocal_rank,
    pick_visit,
)


def make_chunk(text, filename="a.pdf", page_start=3, page_end=3):
    return SearchResult("id-0", "id", filename, text, page_start, page_end, similarity=0.7)


EVIDENCE = [{"document": "a.pdf", "page": 3, "text": "within 14 days"}]


def test_chunk_with_the_answer_is_a_hit_even_across_a_line_break():
    assert holds_answer(make_chunk("Return it within\n14 days of purchase."), EVIDENCE)


@pytest.mark.parametrize(
    "chunk",
    [
        make_chunk("Return it soon."),
        make_chunk("within 14 days", filename="b.pdf"),
        make_chunk("within 14 days", page_start=4, page_end=5),
    ],
    ids=["wrong text", "wrong document", "wrong page"],
)
def test_anything_else_is_a_miss(chunk):
    assert not holds_answer(chunk, EVIDENCE)


def test_first_hit_counts_from_one():
    chunks = [make_chunk("no"), make_chunk("within 14 days"), make_chunk("within 14 days")]
    assert first_hit(chunks, EVIDENCE) == 2
    assert first_hit(chunks[:1], EVIDENCE) is None


def test_scores_on_an_example_worked_out_by_hand():
    ranks = [1, 4, None]
    assert hit_rate(ranks, 1) == pytest.approx(1 / 3)
    assert hit_rate(ranks, 3) == pytest.approx(1 / 3)
    assert hit_rate(ranks, 5) == pytest.approx(2 / 3)
    assert mean_reciprocal_rank(ranks) == pytest.approx((1 + 1 / 4 + 0) / 3)


def test_a_visit_has_the_answer_and_never_changes():
    item = {"id": "q", "evidence": EVIDENCE}
    names = ["a.pdf", "b.pdf", "c.pdf", "d.pdf", "e.pdf", "f.pdf", "g.pdf"]
    visit = pick_visit(item, names, visit=0)
    assert "a.pdf" in visit
    assert len(visit) == VISIT_SIZE
    assert visit == pick_visit(item, names, visit=0)


def test_paper_address_and_fingerprint():
    assert paper_url("1706.03762v7").endswith("/1706/1706.03762v7.pdf")
    assert matches(b"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
    assert not matches(b"abd", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")


def test_every_labelled_answer_exists_in_a_chunk():
    """A typo in a label would look like a search failure, so check the labels themselves.

    GitHub has no copy of the papers, so there only the committed documents are checked.
    """
    documents, questions = load_test_set()
    not_downloaded = {paper["filename"] for paper in load_papers()} - {p.name for p in documents}
    chunks = []
    for path in documents:
        data = path.read_bytes()
        found = extract_pdf(data, MIN_PAGE_CHARS) if path.suffix == ".pdf" else extract_txt(data)
        for chunk in chunk_pages(remove_repeated_edges(found.pages), CHUNK_SIZE, CHUNK_OVERLAP):
            chunks.append(make_chunk(chunk.text, path.name, chunk.page_start, chunk.page_end))

    for question in questions:
        assert bool(question["evidence"]) == (question["kind"] == "answerable"), question["id"]
        for item in question["evidence"]:
            if item["document"] in not_downloaded:
                continue
            assert any(holds_answer(chunk, [item]) for chunk in chunks), (question["id"], item)
