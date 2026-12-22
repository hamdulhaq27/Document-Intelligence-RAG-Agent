"""Tests for header removal and chunking."""

from app.chunking import Chunk, chunk_pages, remove_repeated_edges
from app.ingestion import PageText


def make_pages(texts: list[str]) -> list[PageText]:
    return [PageText(page_number=number, text=text) for number, text in enumerate(texts, start=1)]


# ---------- remove_repeated_edges ----------


def test_header_with_changing_page_number_is_removed():
    pages = make_pages(["Page 1\n\nCats purr.", "Page 2\n\nDogs bark.", "Page 3\n\nCows moo."])
    assert remove_repeated_edges(pages) == make_pages(["Cats purr.", "Dogs bark.", "Cows moo."])


def test_short_document_keeps_all_its_text():
    pages = make_pages(["Refund policy\n\nRefunds take 14 days.", "Shipping\n\nWe ship to Lahore."])
    assert remove_repeated_edges(pages) == pages


def test_same_text_in_the_middle_of_a_page_is_kept():
    body = "Intro {0}\n\nText {0}\n\nDocuMind\n\nMore {0}\n\nEnd {0}"
    bodies = [body.format(word) for word in ("alpha", "beta", "gamma")]
    with_headers = make_pages(["DocuMind\n\n" + text for text in bodies])
    assert remove_repeated_edges(with_headers) == make_pages(bodies)


def test_page_with_only_a_header_is_dropped():
    pages = make_pages(["Header\n\nCats purr.", "Header", "Header\n\nCows moo."])
    assert [page.page_number for page in remove_repeated_edges(pages)] == [1, 3]


# ---------- chunk_pages ----------


def test_chunks_respect_the_size_limit_and_are_numbered_in_order():
    pages = make_pages(["Cats purr when happy. " * 20, "Dogs bark at strangers. " * 20])
    chunks = chunk_pages(pages, chunk_size=100, chunk_overlap=20)
    assert all(len(chunk.text) <= 100 for chunk in chunks)
    assert [chunk.index for chunk in chunks] == list(range(len(chunks)))


def test_finished_pages_are_never_mixed():
    chunks = chunk_pages(make_pages(["Cats purr.", "Dogs bark."]), chunk_size=100, chunk_overlap=0)
    assert chunks == [Chunk(0, "Cats purr.", 1, 1), Chunk(1, "Dogs bark.", 2, 2)]


def test_sentence_across_pages_stays_whole_and_cites_both_pages():
    pages = make_pages(
        [
            "Send items to Lahore.\n\nCard customers receive their",
            "refund within 14 days.\n\nGift cards are final.",
        ]
    )
    assert chunk_pages(pages, chunk_size=60, chunk_overlap=0) == [
        Chunk(0, "Send items to Lahore.", 1, 1),
        Chunk(1, "Card customers receive their refund within 14 days.", 1, 2),
        Chunk(2, "Gift cards are final.", 2, 2),
    ]


def test_chunk_starting_at_the_top_of_a_joined_page_cites_only_that_page():
    chunks = chunk_pages(make_pages(["cats and", "dogs too"]), chunk_size=9, chunk_overlap=0)
    assert chunks == [Chunk(0, "cats and", 1, 1), Chunk(1, "dogs too", 2, 2)]


def test_pages_are_not_joined_across_a_skipped_page():
    pages = [PageText(1, "The refund takes"), PageText(3, "blue and green colours.")]
    chunks = chunk_pages(pages, chunk_size=100, chunk_overlap=0)
    assert [(chunk.page_start, chunk.page_end) for chunk in chunks] == [(1, 1), (3, 3)]


def test_txt_chunks_have_no_page_number():
    chunks = chunk_pages([PageText(None, "Refunds take 14 days.")], chunk_size=100, chunk_overlap=0)
    assert chunks == [Chunk(0, "Refunds take 14 days.", None, None)]
