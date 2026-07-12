from __future__ import annotations

import re
from pathlib import Path


def safe_image_name(filename: str | None) -> str:
    """Return a bounded filename stem that cannot escape the job directory."""
    name = Path(filename or "upload.png").name
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", Path(name).stem).strip("._") or "upload"
    return stem[:80]
