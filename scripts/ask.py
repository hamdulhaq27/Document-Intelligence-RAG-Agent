"""Manual end-to-end check: index one file, then ask one question through Groq.

Run from the project folder:
    python -m scripts.ask docs/DocuMind_PRD_v2.pdf "Which model writes the answers?"

It uses a temporary data folder, so it never touches your real documents.
It sends the question and the top chunks to Groq, so GROQ_API_KEY must be set.
"""

import argparse
import logging
import sys
import tempfile
from pathlib import Path

from app import config
from app.answering import Answerer, AnswerServiceError, InvalidQuestionError
from app.embeddings import Embedder
from app.ingestion import IngestionError
from app.llm import MissingApiKeyError, make_llm
from app.registry import Registry
from app.service import DocumentService
from app.vector_store import VectorStore


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file", type=Path, help="a PDF or TXT file to index")
    parser.add_argument("question")
    parser.add_argument(
        "--show-raw", action="store_true", help="also print the model's unchecked reply (debugging)"
    )
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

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

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        data = Path(folder)
        embedder = Embedder(config.EMBEDDING_MODEL, config.EMBEDDING_REVISION)
        store = VectorStore(data / "chroma", config.EMBEDDING_ID)
        service = DocumentService(Registry(data / "registry.db"), store, embedder, data / "uploads")
        answerer = Answerer(
            embedder,
            store,
            llm,
            config.TOP_K,
            config.MIN_SIMILARITY,
            config.MAX_QUESTION_CHARS,
        )

        try:
            result = service.ingest(args.file.read_bytes(), args.file.name)
            print(f"\nIndexed {result.chunk_count} chunks from {result.page_count} page(s).")
            answer = answerer.ask(args.question)
        except (IngestionError, InvalidQuestionError, AnswerServiceError) as error:
            print(f"\nError: {error.message}")
            return 1

    print(f"\nStatus: {answer.status}" + (f" ({answer.reason})" if answer.reason else ""))
    print(f"Answer: {answer.text}")
    if answer.dropped_labels:
        print(f"Citations dropped (never sent): {', '.join(answer.dropped_labels)}")
    for citation in answer.citations:
        pages = f"{citation.page_start}-{citation.page_end}" if citation.page_start else "n/a"
        print(f"\n[{citation.label}] {citation.filename}, pages {pages}")
        print(f"    score {citation.similarity:.3f}")
        print(f"    {citation.excerpt[:200]!r}")

    if args.show_raw:
        print(f"\nRaw model reply (not shown to users): {answer.raw_reply!r}")
    print("\nAll retrieved chunks (best first):")
    for chunk in answer.candidates:
        used = "sent" if chunk.similarity >= config.MIN_SIMILARITY else "below cutoff"
        print(f"  {chunk.similarity:.3f}  {chunk.chunk_id[-6:]}  {used}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
