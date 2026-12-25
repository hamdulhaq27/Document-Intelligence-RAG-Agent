"""Measures how often search finds the text that answers a question.

Run from the project folder, after downloading the papers once:
    python -m evaluation.download
    python -m evaluation.retrieval
    python -m evaluation.retrieval --model minilm

It indexes the test documents in a temporary folder, exactly as the app does, and
asks every question twice: once against all the documents, which is a stress test,
and once as in a real visit, against the right document and a few others. It never
calls Groq, so it costs nothing.

Documents we may not publish go in evaluation/private/, which Git ignores,
together with their own questions.json. Without that folder, only the public
documents and questions are used.
"""

import argparse
import json
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from app import config
from app.embeddings import Embedder
from app.registry import Registry
from app.service import DocumentService
from app.vector_store import SearchResult, VectorStore
from evaluation.download import load_papers

ROOT = Path(__file__).parent.parent
QUESTIONS = ROOT / "evaluation" / "questions.json"
PAPERS = ROOT / "evaluation" / "documents"  # filled by evaluation/download.py
IN_REPOSITORY = [ROOT / "docs" / "DocuMind_PRD_v2.1.pdf", ROOT / "assets" / "store-policy.txt"]
PRIVATE = ROOT / "evaluation" / "private"
SEARCH_DEPTH = 20  # look further than the app does, to see how far away a miss was
VISIT_SIZE = config.MAX_DOCUMENTS_PER_VISIT
VISITS = 20  # visits tried per question, each with other random documents
KS = (1, 3, 5, 8, 10)

MINILM = "sentence-transformers/all-MiniLM-L6-v2"
MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


class MiniLMEmbedder(Embedder):
    """MiniLM was trained differently from BGE: no question prefix, and mean pooling."""

    def embed_query(self, question: str) -> NDArray[np.float32]:
        return self._embed_batch([question])[0]

    def _pool(
        self, token_vectors: NDArray[np.float32], attention_mask: NDArray[np.int64]
    ) -> NDArray[np.float32]:
        # The average of the real tokens. The mask is 0 for padding, so padding is left out.
        mask = attention_mask[:, :, None]
        return (token_vectors * mask).sum(axis=1) / mask.sum(axis=1)


@dataclass(frozen=True)
class Outcome:
    question_id: str
    author: str  # who wrote the question
    kind: str  # "answerable", "unrelated" or "near_topic"
    rank: int | None  # position of the first chunk that holds the answer; None if not found
    best_similarity: float
    visit_ranks: list[int | None]  # the same two results, once per simulated visit
    visit_similarities: list[float]


def holds_answer(chunk: SearchResult, evidence: list[dict]) -> bool:
    """True if the chunk contains the answer text, from the right document and page."""
    return any(
        chunk.filename == item["document"]
        and _covers_page(chunk, item["page"])
        and _one_line(item["text"]) in _one_line(chunk.text)
        for item in evidence
    )


def _covers_page(chunk: SearchResult, page: int | None) -> bool:
    if page is None or chunk.page_start is None or chunk.page_end is None:
        return page is None and chunk.page_start is None  # TXT files have no pages
    return chunk.page_start <= page <= chunk.page_end


def _one_line(text: str) -> str:
    return " ".join(text.split())


def first_hit(chunks: list[SearchResult], evidence: list[dict]) -> int | None:
    """Return the rank (1 is best) of the first chunk that holds the answer."""
    for rank, chunk in enumerate(chunks, start=1):
        if holds_answer(chunk, evidence):
            return rank
    return None


def hit_rate(ranks: list[int | None], k: int) -> float:
    """The share of questions whose answer is in the top `k` chunks."""
    return sum(rank is not None and rank <= k for rank in ranks) / len(ranks)


def mean_reciprocal_rank(ranks: list[int | None]) -> float:
    """1.0 if every answer is first. Second place earns 1/2, third 1/3, not found 0."""
    return sum(1 / rank for rank in ranks if rank is not None) / len(ranks)


def load_test_set() -> tuple[list[Path], list[dict]]:
    """Return the documents and the questions, with the private ones if they are there."""
    documents = [*IN_REPOSITORY, *sorted(PAPERS.glob("*.pdf")), *sorted(PRIVATE.glob("*.pdf"))]
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    private_questions = PRIVATE / "questions.json"
    if private_questions.exists():
        questions += json.loads(private_questions.read_text(encoding="utf-8"))
    return documents, questions


def missing_papers() -> list[str]:
    names = [paper["filename"] for paper in load_papers()]
    return [name for name in names if not (PAPERS / name).exists()]


def pick_visit(item: dict, names: list[str], visit: int) -> set[str]:
    """Choose the documents of one visit: the ones with the answer, then random others."""
    # Seeded with the question and visit, so every run and both models get the same visits.
    chooser = random.Random(f"{item['id']}{visit}")
    needed = sorted({evidence["document"] for evidence in item["evidence"]})
    others = [name for name in names if name not in needed]
    return {*needed, *chooser.sample(others, VISIT_SIZE - len(needed))}


def run(embedder: Embedder, model_id: str) -> list[Outcome]:
    """Index the documents, then search for every question."""
    documents, questions = load_test_set()
    # A visitor may add 5 documents. The test uses more, which makes searching harder.
    config.MAX_DOCUMENTS_PER_VISIT = len(documents)
    names = sorted(path.name for path in documents)
    # Windows can't delete Chroma's open files, so cleanup errors are ignored.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        data = Path(folder)
        store = VectorStore(data / "chroma", model_id)
        service = DocumentService(Registry(data / "registry.db"), store, embedder, data / "uploads")
        total_chunks = 0
        for number, path in enumerate(documents, start=1):
            print(f"\rIndexing document {number} of {len(documents)}", end="", flush=True)
            total_chunks += service.ingest(path.read_bytes(), path.name).chunk_count

        outcomes = []
        for item in questions:
            # Rank every chunk once. A visit's ranking is this list without the other documents.
            chunks = store.search(embedder.embed_query(item["question"]), total_chunks)
            visits = []
            for visit in range(VISITS):
                chosen = pick_visit(item, names, visit)
                in_visit = [chunk for chunk in chunks if chunk.filename in chosen]
                visits.append(in_visit[:SEARCH_DEPTH])
            outcomes.append(
                Outcome(
                    question_id=item["id"],
                    author=item["author"],
                    kind=item["kind"],
                    rank=first_hit(chunks[:SEARCH_DEPTH], item["evidence"]),
                    best_similarity=chunks[0].similarity,
                    visit_ranks=[first_hit(visit, item["evidence"]) for visit in visits],
                    visit_similarities=[visit[0].similarity for visit in visits],
                )
            )
        store.close()
    return outcomes


def report(outcomes: list[Outcome], cutoff: float) -> None:
    answerable = [outcome for outcome in outcomes if outcome.kind == "answerable"]
    ranks = [outcome.rank for outcome in answerable]

    print(f"\n{'question':<14}{'rank':>5}{'best score':>12}")
    for outcome in outcomes:
        rank = outcome.rank or "-"
        print(f"{outcome.question_id:<14}{rank:>5}{outcome.best_similarity:>12.3f}")

    visit_ranks = [rank for outcome in answerable for rank in outcome.visit_ranks]
    print(f"\nSearch, {len(answerable)} answerable questions")
    print(f"{'':<18}{'all documents':>15}{f'visit of {VISIT_SIZE}':>12}")
    for k in KS:
        print(f"  Hit Rate@{k:<7}{hit_rate(ranks, k):>14.0%}{hit_rate(visit_ranks, k):>12.0%}")
    both = mean_reciprocal_rank(ranks), mean_reciprocal_rank(visit_ranks)
    print(f"  {'MRR':<16}{both[0]:>14.2f}{both[1]:>12.2f}")
    for author in sorted({outcome.author for outcome in answerable}):
        own = [outcome for outcome in answerable if outcome.author == author]
        own_ranks = [outcome.rank for outcome in own]
        own_visits = [rank for outcome in own for rank in outcome.visit_ranks]
        both = hit_rate(own_ranks, config.TOP_K), hit_rate(own_visits, config.TOP_K)
        label = f"@{config.TOP_K} {author} ({len(own)})"
        print(f"  {label:<16}{both[0]:>14.0%}{both[1]:>12.0%}")

    print(f"\nGate A, questions stopped by the cutoff of {cutoff:.2f}")
    for kind in ("answerable", "unrelated", "near_topic"):
        group = [outcome for outcome in outcomes if outcome.kind == kind]
        stopped = sum(outcome.best_similarity < cutoff for outcome in group)
        scores = [score for outcome in group for score in outcome.visit_similarities]
        in_visits = sum(score < cutoff for score in scores) / len(scores)
        print(f"  {kind:<16}{f'{stopped} of {len(group)}':>14}{in_visits:>12.0%}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=["bge", "minilm"], default="bge")
    args = parser.parse_args()
    if missing_papers():
        raise SystemExit("Papers are missing. Run this first: python -m evaluation.download")

    if args.model == "minilm":
        embedder: Embedder = MiniLMEmbedder(MINILM, MINILM_REVISION)
        model_id = f"{MINILM}@{MINILM_REVISION}"
    else:
        embedder = Embedder(config.EMBEDDING_MODEL, config.EMBEDDING_REVISION)
        model_id = config.EMBEDDING_ID

    print(f"Model: {model_id}")
    report(run(embedder, model_id), config.MIN_SIMILARITY)


if __name__ == "__main__":
    main()
