"""Application settings.

Every value can be overridden with an environment variable, so limits and
thresholds live outside the code (PRD section 5, Configurability).
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Copies lines from a local .env file into the environment. A value that is
# already set in the environment wins, so Docker and CI can override the file.
load_dotenv()
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

# A PDF page with fewer alphanumeric characters than this is treated as
# textless (for example a scanned image) and skipped with a warning.
MIN_PAGE_CHARS = int(os.getenv("MIN_PAGE_CHARS", "20"))

# Chunk length and overlap, in characters (ADR-013). Changing either one
# only affects new uploads, so existing documents must be re-indexed.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))

# The embedding model and the exact version of its files. Vectors from
# different models can't be compared, so changing either needs a re-index.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
EMBEDDING_REVISION = os.getenv("EMBEDDING_REVISION", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a")

# Saved inside Chroma, so opening it with a different model or version fails loudly.
EMBEDDING_ID = f"{EMBEDDING_MODEL}@{EMBEDDING_REVISION}"

# Everything DocuMind saves lives in this one folder. Each visit gets its own
# folder inside VISITS_DIR, so visitors can never see each other's documents.
DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
VISITS_DIR = DATA_DIR / "visits"

# Limits for a public site. Memory, processor time and Groq's free daily
# questions are shared by every visitor, so no one may use them all.
MAX_DOCUMENTS_PER_VISIT = int(os.getenv("MAX_DOCUMENTS_PER_VISIT", "5"))
MAX_CHUNKS_PER_DOCUMENT = int(os.getenv("MAX_CHUNKS_PER_DOCUMENT", "500"))  # about 110 pages
MAX_QUESTIONS_PER_VISIT = int(os.getenv("MAX_QUESTIONS_PER_VISIT", "10"))
MAX_QUESTIONS_PER_DAY = int(os.getenv("MAX_QUESTIONS_PER_DAY", "90"))  # Groq's free plan: 100

# How many chunks to fetch, and the lowest similarity that still counts as evidence.
# Measured with evaluation/retrieval.py on 71 questions, 5 documents at a time: the
# answer is in the top 5 for 77% and in the top 8 for 84%. No answerable question
# scored below 0.50.
TOP_K = int(os.getenv("TOP_K", "8"))
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.50"))


# The language model that writes answers (ADR-019). The key is a secret:
# it comes from the environment only, and must never be logged or printed.
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
# gpt-oss thinks before it answers. "low" keeps that short, which saves time and tokens.
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "low")
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "60"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "3"))
# Upper limit for one reply. For gpt-oss it also counts the hidden thinking tokens.
MAX_ANSWER_TOKENS = int(os.getenv("MAX_ANSWER_TOKENS", "1500"))
MAX_QUESTION_CHARS = int(os.getenv("MAX_QUESTION_CHARS", "1000"))
