"""Downloads the research papers used by the evaluation (about 54 MB).

Run once from the project folder:
    python -m evaluation.download

We list the papers instead of committing them: they belong to their authors. Each
one is checked against a SHA-256 fingerprint, so every run tests the same text.
The files come from arXiv's public copy on Google Cloud Storage.
"""

import hashlib
import json
import urllib.request
from pathlib import Path

FOLDER = Path(__file__).parent / "documents"
PAPERS = Path(__file__).parent / "papers.json"
MIRROR = "https://storage.googleapis.com/arxiv-dataset/arxiv/arxiv/pdf"
TIMEOUT_SECONDS = 60


def load_papers() -> list[dict]:
    return json.loads(PAPERS.read_text(encoding="utf-8"))


def paper_url(arxiv_id: str) -> str:
    """1706.03762v7 is kept in the folder 1706, the year and month it appeared."""
    return f"{MIRROR}/{arxiv_id.split('.')[0]}/{arxiv_id}.pdf"


def matches(data: bytes, sha256: str) -> bool:
    return hashlib.sha256(data).hexdigest() == sha256


def main() -> None:
    papers = load_papers()
    FOLDER.mkdir(exist_ok=True)
    for number, paper in enumerate(papers, start=1):
        path = FOLDER / paper["filename"]
        progress = f"{number:>2} of {len(papers)}  {path.name}"
        if path.exists() and matches(path.read_bytes(), paper["sha256"]):
            print(f"{progress}: already here")
            continue
        with urllib.request.urlopen(paper_url(paper["arxiv_id"]), timeout=TIMEOUT_SECONDS) as reply:
            data = reply.read()
        # Check before saving: a changed or broken file must never reach the test set.
        if not matches(data, paper["sha256"]):
            raise SystemExit(f"{progress}: the file is not the one we tested. Nothing was saved.")
        path.write_bytes(data)
        print(f"{progress}: downloaded")


if __name__ == "__main__":
    main()
