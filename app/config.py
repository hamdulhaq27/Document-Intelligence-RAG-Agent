"""Application settings.

Every value can be overridden with an environment variable, so limits and
thresholds live outside the code (PRD section 5, Configurability).
"""

import os
from pathlib import Path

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

# Everything DocuMind saves lives in this one folder, so it is easy to back up.
DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
CHROMA_DIR = DATA_DIR / "chroma"
UPLOAD_DIR = DATA_DIR / "uploads"
REGISTRY_PATH = DATA_DIR / "registry.db"