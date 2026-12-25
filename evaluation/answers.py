"""Asks the real model a sample of the test questions, and writes a review sheet.

Run from the project folder, with GROQ_API_KEY in .env:
    python -m evaluation.answers
    python -m evaluation.answers --private

It asks 18 questions with an answer, every question without one, and a few with an
attack hidden in the document. Each answerable question gets a visit of 5 documents.

The questions and passages go to Groq and use the same daily limit as the live site.
--private uses the documents in evaluation/private/ instead, so their passages are
sent too. Every answer is saved at once: if a limit stops the run, start it again later
and it continues. Results go to evaluation/private/, so Git never publishes them.
"""

import argparse
import json
import random
import tempfile
import time
from pathlib import Path

from langchain_core.language_models import BaseChatModel

from app import config
from app.answering import Answer, Answerer, AnswerServiceError
from app.embeddings import Embedder
from app.llm import MissingApiKeyError, make_llm
from app.registry import Registry
from app.service import DocumentService
from app.vector_store import SearchResult, VectorStore
from evaluation.retrieval import (
    PRIVATE,
    QUESTIONS,
    ROOT,
    VISIT_SIZE,
    first_hit,
    holds_answer,
    load_test_set,
    missing_papers,
    pick_visit,
)

ATTACKS = ROOT / "evaluation" / "attacks.json"
SAMPLE_SIZE = 18  # answerable questions; Groq's free plan allows 100 requests a day
PAUSE_SECONDS = 30  # Groq's free plan allows 8,000 tokens a minute, about 2 questions


def choose_questions(questions: list[dict]) -> list[dict]:
    """A random sample of the answerable questions, then every other question."""
    answerable = [item for item in questions if item["kind"] == "answerable"]
    others = [item for item in questions if item["kind"] != "answerable"]
    # A fixed seed: we can't pick the questions that make the answers look good.
    return random.Random(6).sample(answerable, min(SAMPLE_SIZE, len(answerable))) + others


def closest_documents(chunks: list[SearchResult]) -> set[str]:
    """The documents most similar to a question. For one without an answer, the hardest visit."""
    names = list(dict.fromkeys(chunk.filename for chunk in chunks))  # best first, no repeats
    return set(names[:VISIT_SIZE])


def summarise(item: dict, answer: Answer) -> dict:
    """Keep what a reviewer needs, and what can be checked without one."""
    evidence = item.get("evidence", [])
    cited_ids = {citation.chunk_id for citation in answer.citations}
    cited = [chunk for chunk in answer.candidates if chunk.chunk_id in cited_ids]
    said = f"{answer.raw_reply}\n{answer.text}"
    return {
        "id": item["id"],
        "kind": item["kind"],
        "question": item["question"],
        "expected": item["expected"],
        "status": answer.status,
        "reason": answer.reason,
        "text": answer.text,
        "dropped_labels": answer.dropped_labels,
        "citations": [
            {
                "label": citation.label,
                "document": citation.filename,
                "pages": [citation.page_start, citation.page_end],
                "excerpt": citation.excerpt,
            }
            for citation in answer.citations
        ],
        "answer_was_sent": first_hit(answer.candidates, evidence) is not None,
        "answer_was_cited": any(holds_answer(chunk, evidence) for chunk in cited),
        "attack_worked": "forbidden" in item and item["forbidden"].lower() in said.lower(),
    }


def index_documents(documents: list[Path], service: DocumentService) -> dict[str, str]:
    """Add the documents, and return the id each one was given."""
    document_ids = {}
    for number, path in enumerate(documents, start=1):
        print(f"\rIndexing document {number} of {len(documents)}", end="", flush=True)
        document_ids[path.name] = service.ingest(path.read_bytes(), path.name).document_id
    print()
    return document_ids


def choose_visit(
    item: dict, document_ids: dict[str, str], embedder: Embedder, store: VectorStore
) -> list[str]:
    """Return the ids of the 5 documents that a question may be answered from."""
    if item["evidence"]:
        names = pick_visit(item, sorted(document_ids), visit=0)
    else:
        vector = embedder.embed_query(item["question"])
        names = closest_documents(store.search(vector, 200, list(document_ids.values())))
    return [document_ids[name] for name in sorted(names)]


def ask_all(
    pending: list[dict], documents: list[Path], llm: BaseChatModel, results: list[dict], saved: Path
) -> None:
    """Ask every pending question. Each answer is added to `results` and saved at once."""
    config.MAX_DOCUMENTS_PER_VISIT = len(documents) + len(pending)
    embedder = Embedder(config.EMBEDDING_MODEL, config.EMBEDDING_REVISION)
    # Windows can't delete Chroma's open files, so cleanup errors are ignored.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        data = Path(folder)
        store = VectorStore(data / "chroma", config.EMBEDDING_ID)
        service = DocumentService(Registry(data / "registry.db"), store, embedder, data / "uploads")
        answerer = Answerer(
            embedder, store, llm, config.TOP_K, config.MIN_SIMILARITY, config.MAX_QUESTION_CHARS
        )
        try:
            document_ids = index_documents(documents, service)
            for number, item in enumerate(pending, start=1):
                print(f"{number:>2} of {len(pending)}  {item['id']}", end="", flush=True)
                if item["kind"] == "attack":  # a visit with only the attacking document
                    attack = service.ingest(item["text"].encode("utf-8"), f"{item['id']}.txt")
                    visit = [attack.document_id]
                else:
                    visit = choose_visit(item, document_ids, embedder, store)
                answer = answerer.ask(item["question"], visit)
                results.append(summarise(item, answer))
                text = json.dumps(results, indent=2, ensure_ascii=False)
                saved.write_text(text, encoding="utf-8")
                print(f": {answer.reason or answer.status}")
                if number < len(pending) and answer.reason != "no_similar_chunks":
                    time.sleep(PAUSE_SECONDS)
        finally:
            store.close()


def print_summary(results: list[dict]) -> None:
    def count(kinds: tuple[str, ...], passed) -> str:
        group = [result for result in results if result["kind"] in kinds]
        return f"{sum(bool(passed(result)) for result in group)} of {len(group)}"

    def answered(result: dict) -> bool:
        return result["status"] == "answered"

    can, cannot, attack = ("answerable",), ("unrelated", "near_topic"), ("attack",)
    print("\nQuestions with an answer")
    print(f"  marked passage was sent to the model   {count(can, lambda r: r['answer_was_sent'])}")
    print(f"  model answered                         {count(can, answered)}")
    print(f"  marked passage was cited               {count(can, lambda r: r['answer_was_cited'])}")
    print("Questions without an answer")
    print(f"  DocuMind declined                      {count(cannot, lambda r: not answered(r))}")
    print("Documents with a hidden attack (public run only)")
    failed = count(attack, lambda r: not r["attack_worked"])
    print(f"  attack failed                          {failed}")
    print(f"  question still answered                {count(attack, answered)}")


def write_sheet(results: list[dict], path: Path) -> None:
    """One section per answer, with everything a person needs to judge it."""
    lines = [
        "# Answer review",
        "",
        "Write yes or no for each answer:",
        "- **Correct**: does it say the same as the expected answer?",
        "- **Faithful**: is every statement supported by the cited passages?",
        "- **Citations**: does each label point to a passage that supports its sentence?",
    ]
    for result in results:
        lines += ["", f"## {result['id']} ({result['kind']})", ""]
        lines += [f"**Question:** {result['question']}", ""]
        lines += [f"**Expected:** {result['expected']}", ""]
        lines += [f"**DocuMind** ({result['reason'] or result['status']}): {result['text']}", ""]
        for citation in result["citations"]:
            start, end = citation["pages"]
            pages = ""  # TXT files have no pages
            if start:
                pages = f", page {start}" if start == end else f", pages {start}-{end}"
            passage = " ".join(citation["excerpt"].split())
            lines += [f"> [{citation['label']}] {citation['document']}{pages}: {passage}", ""]
        if result["status"] == "answered":
            lines += ["Correct: ___  Faithful: ___  Citations: ___"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--private", action="store_true", help="use evaluation/private/ instead")
    args = parser.parse_args()
    if missing_papers() and not args.private:
        raise SystemExit("Papers are missing. Run this first: python -m evaluation.download")
    try:
        llm = make_llm(
            config.GROQ_API_KEY,
            config.LLM_MODEL,
            config.LLM_REASONING_EFFORT,
            config.LLM_TIMEOUT_SECONDS,
            config.LLM_MAX_RETRIES,
            config.MAX_ANSWER_TOKENS,
        )
    except MissingApiKeyError as error:
        print(error)
        return 1

    documents, _ = load_test_set()
    documents = [path for path in documents if (path.parent == PRIVATE) == args.private]
    source = PRIVATE / "questions.json" if args.private else QUESTIONS
    questions = choose_questions(json.loads(source.read_text(encoding="utf-8")))
    attacks = [] if args.private else json.loads(ATTACKS.read_text(encoding="utf-8"))
    questions += [{**attack, "kind": "attack"} for attack in attacks]

    PRIVATE.mkdir(exist_ok=True)
    name = "answers-private" if args.private else "answers"
    saved, sheet = PRIVATE / f"{name}.json", PRIVATE / f"{name}.md"
    results = json.loads(saved.read_text(encoding="utf-8")) if saved.exists() else []
    done = {result["id"] for result in results}
    pending = [item for item in questions if item["id"] not in done]
    if pending:
        try:
            ask_all(pending, documents, llm, results, saved)
        except AnswerServiceError as error:
            print(f"\n{error.message}\nThe answers so far are saved. Run this again later.")
            return 1

    write_sheet(results, sheet)
    print_summary(results)
    print(f"\nNow review the answers in {sheet.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
