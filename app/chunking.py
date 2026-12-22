"""Text cleanup and chunking.

Turns the extracted pages of one document into small pieces of text that
remember which page or pages they came from.
"""

import re
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, replace

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.ingestion import PageText

EDGE_PARAGRAPHS = 2  # how many paragraphs to check at the top and bottom of a page
MIN_REPEATS = 3  # fewer repeats than this could be a coincidence

# A page that ends with . ! or ? (and maybe a closing quote or bracket) is finished.
_SENTENCE_END = re.compile(r"[.!?][\"'”’)\]]*$")


@dataclass(frozen=True)
class Chunk:
    index: int  # position in the document, starting at 0
    text: str
    page_start: int | None  # None for TXT files
    page_end: int | None  # same as page_start unless a sentence crosses pages


def _edge_positions(paragraph_count: int) -> set[int]:
    """Return the positions of the first and last paragraphs of a page."""
    top = range(min(EDGE_PARAGRAPHS, paragraph_count))
    bottom = range(max(0, paragraph_count - EDGE_PARAGRAPHS), paragraph_count)
    return {*top, *bottom}


def _without_numbers(paragraph: str) -> str:
    """Make 'Page 3' and 'Page 4' compare as equal."""
    return re.sub(r"\d+", "#", paragraph)


def remove_repeated_edges(pages: list[PageText]) -> list[PageText]:
    """Remove headers and footers: page-edge text repeated on most pages."""
    split_pages = [page.text.split("\n\n") for page in pages]

    counts: Counter[str] = Counter()
    for paragraphs in split_pages:
        # A set, so text that appears twice on one page counts once.
        counts.update({_without_numbers(paragraphs[i]) for i in _edge_positions(len(paragraphs))})

    needed = max(MIN_REPEATS, len(pages) / 2)
    repeated = {text for text, count in counts.items() if count >= needed}

    cleaned = []
    for page, paragraphs in zip(pages, split_pages, strict=True):
        edges = _edge_positions(len(paragraphs))
        kept = [
            paragraph
            for i, paragraph in enumerate(paragraphs)
            if not (i in edges and _without_numbers(paragraph) in repeated)
        ]
        if kept:
            cleaned.append(replace(page, text="\n\n".join(kept)))
    return cleaned


def _continues(previous: PageText, page: PageText) -> bool:
    """True if `page` directly follows `previous`, which stops mid-sentence."""
    if previous.page_number is None or page.page_number is None:
        return False
    is_next_page = page.page_number == previous.page_number + 1
    return is_next_page and not _SENTENCE_END.search(previous.text)


def _group_continuing_pages(pages: list[PageText]) -> list[list[PageText]]:
    """Group pages that must be split together because a sentence runs on."""
    groups: list[list[PageText]] = []
    for page in pages:
        if groups and _continues(groups[-1][-1], page):
            groups[-1].append(page)
        else:
            groups.append([page])
    return groups


def chunk_pages(pages: list[PageText], chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Split a document into chunks that know which pages they came from."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, add_start_index=True
    )
    chunks: list[Chunk] = []
    for group in _group_continuing_pages(pages):
        joined = " ".join(page.text for page in group)

        # Where each page begins inside the joined text.
        starts = [0]
        for page in group[:-1]:
            starts.append(starts[-1] + len(page.text) + 1)  # +1 for the joining space

        for piece in splitter.create_documents([joined]):
            first = piece.metadata["start_index"]
            last = first + len(piece.page_content) - 1
            chunks.append(
                Chunk(
                    index=len(chunks),
                    text=piece.page_content,
                    page_start=group[bisect_right(starts, first) - 1].page_number,
                    page_end=group[bisect_right(starts, last) - 1].page_number,
                )
            )
    return chunks
