"""Application settings.

Every value can be overridden with an environment variable, so limits and
thresholds live outside the code (PRD section 5, Configurability).
"""

import os

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

# A PDF page with fewer alphanumeric characters than this is treated as
# textless (for example a scanned image) and skipped with a warning.
MIN_PAGE_CHARS = int(os.getenv("MIN_PAGE_CHARS", "20"))
